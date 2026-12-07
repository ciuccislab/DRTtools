%MAKE_BHT_FIGURES Reproduce the manual's Bayesian-Hilbert-transform figures.
% Run this script from any folder in a complete DRTtools release.
% Dataset: all 107 points of the bundled LIB_data.txt experimental spectrum.
% Model: Gaussian basis, extended-window grid, FWHM coefficient 0.5,
% first-order derivative penalty, fitted series inductance, default flat
% nuisance priors and same-component residual-noise assignment.
% Search: eight deterministic starts per component. Score Monte Carlo:
% 2000 draws per marginal, seed 0. No measurements are discarded.
%
% Standardized residual = (Hilbert prediction - observation) / s_H,
% where s_H is the returned band_re_agm or band_im_agm (one standard
% deviation, including prediction, nuisance-term and noise variance).

figure_dir = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(fileparts(figure_dir)));
addpath(root); setup_drttools();
output_dir = fullfile(figure_dir, 'faithful');
if ~isfolder(output_dir), mkdir(output_dir); end
[freq, Z] = read_eis_file(fullfile(root, 'import file samples', ...
    'text files', 'LIB_data.txt'));
options = struct('inductance', true, 'num_mc_samples', 2000, 'seed', 0);
bht = fit_bht(freq, Z, options);
make_all_plots(bht, output_dir);
fprintf('BHT manual figures: LIB_data.txt, %d points; no rows discarded.\n',numel(bht.freq));
fprintf('Maximum |standardized residual|, real/imaginary: %.8g %.8g\n', ...
    max(abs(bht.res_H_re./bht.band_re_agm)), ...
    max(abs(bht.res_H_im./bht.band_im_agm)));
disp(bht.out_scores)

function make_all_plots(b, folder)
    blue = [0, .42, .76]; orange = [.85, .37, .01];
    % Both complete BHT means are retained; grey regions lie outside the
    % measured characteristic-time window and are not omitted from the plot.
    fig = new_figure(15.5, 8.5);
    ax = axes(fig, 'Position', [.12 .22 .84 .71]); hold(ax,'on');
    set(ax,'XScale','log');
    tau = b.tau_fine;
    y = [b.gamma_fine_re; b.gamma_fine_im];
    pad = .08*(max(y)-min(y)); lim = [min(y)-pad, max(y)+pad];
    window = [1/(2*pi*max(b.freq)), 1/(2*pi*min(b.freq))];
    fill(ax,[tau(1) window(1) window(1) tau(1)], ...
        lim([1 1 2 2]), [.93 .93 .93], 'EdgeColor','none','HandleVisibility','off');
    fill(ax,[window(2) tau(end) tau(end) window(2)], ...
        lim([1 1 2 2]), [.93 .93 .93], 'EdgeColor','none','HandleVisibility','off');
    plot(ax,tau,b.gamma_fine_re,'-','Color',blue,'LineWidth',1.6);
    plot(ax,tau,b.gamma_fine_im,'-','Color',orange,'LineWidth',1.6);
    yline(ax,0,'-','Color',[.5 .5 .5],'LineWidth',.7,'HandleVisibility','off');
    xline(ax,window(1),'--','Color',[.5 .5 .5],'HandleVisibility','off');
    xline(ax,window(2),'--','Color',[.5 .5 .5],'HandleVisibility','off');
    xlim(ax,[tau(1),tau(end)]); ylim(ax,lim);
    xlabel(ax,'\tau / s'); ylabel(ax,'\gamma(ln \tau) / \Omega');
    lg=legend(ax,{'From Z\prime','From Z\prime\prime'},'Location','northwest');
    set(lg,'Box','off','FontName','Helvetica','FontSize',10);
    style(ax,11,12);
    save_pdf(fig,fullfile(folder,'bht_drt.pdf'),15.5,8.5);

    % Direct comparison with both measured impedance components.
    fig = new_figure(15.5,8.5);
    for part = 1:2
        ax = axes(fig,'Position',[.11+(part-1)*.5 .22 .36 .68]); hold(ax,'on');
        f=b.freq;
        if part==1
            obs=real(b.Z); own=b.mu_Z_re; predicted=b.mu_Z_H_re_agm;
            width=3*b.band_re_agm; lab='Z\prime / \Omega'; panel='A';
        else
            obs=-imag(b.Z); own=-b.mu_Z_im; predicted=-b.mu_Z_H_im_agm;
            width=3*b.band_im_agm; lab='-Z\prime\prime / \Omega'; panel='B';
        end
        fill(ax,[f;flipud(f)],[predicted-width;flipud(predicted+width)], ...
            [.85 .92 .97],'EdgeColor','none','FaceAlpha',1);
        data = plot(ax,f,obs,'o','Color',[.8 .22 .13],'MarkerSize',3.5, ...
            'MarkerFaceColor','none','LineWidth',.75);
        ownline = plot(ax,f,own,'-','Color',[.15 .15 .15],'LineWidth',1.2);
        hline = plot(ax,f,predicted,'--','Color',blue,'LineWidth',1.4);
        set(ax,'XScale','log'); xlim(ax,[min(f) max(f)]);
        xticks(ax,10.^(-2:2:2));
        xlabel(ax,'f / Hz'); ylabel(ax,lab); style(ax,10,11);
        text(ax,.01,1.04,panel,'Units','normalized','VerticalAlignment','bottom', ...
            'FontName','Helvetica','FontSize',12,'FontWeight','bold');
        if part==1
            lg=legend(ax,[data ownline hline],{'Data','Own-part fit','Hilbert prediction'}, ...
                'Location','northwest','FontSize',8);
            set(lg,'Box','off');
        end
    end
    save_pdf(fig,fullfile(folder,'bht_components.pdf'),15.5,8.5);

    % Paired panels are printed at about 8 cm in the manual; larger source
    % fonts keep the final labels readable. All points, including outliers,
    % are included in the axis range.
    for part=1:2
        if part==1
            r=b.res_H_re./b.band_re_agm; tag='re';
        else
            r=b.res_H_im./b.band_im_agm; tag='im';
        end
        fig=new_figure(13,8.5);
        ax=axes(fig,'Position',[.19 .27 .77 .67]); hold(ax,'on');
        f=b.freq; lo=min(f); hi=max(f);
        fill(ax,[lo hi hi lo],[-3 -3 3 3],[.95 .95 .95], ...
            'EdgeColor','none','HandleVisibility','off');
        fill(ax,[lo hi hi lo],[-2 -2 2 2],[.88 .92 .96], ...
            'EdgeColor','none','HandleVisibility','off');
        fill(ax,[lo hi hi lo],[-1 -1 1 1],[.77 .85 .93], ...
            'EdgeColor','none','HandleVisibility','off');
        for level=[-3 -2 -1 1 2 3]
            yline(ax,level,':','Color',[.45 .45 .45],'LineWidth',.7,'HandleVisibility','off');
        end
        yline(ax,0,'-','Color',[.25 .25 .25],'LineWidth',.8,'HandleVisibility','off');
        plot(ax,f,r,'o','Color',[.75 .2 .12],'MarkerFaceColor','none', ...
            'MarkerSize',4.2,'LineWidth',.8);
        set(ax,'XScale','log'); xlim(ax,[lo hi]);
        xticks(ax,10.^(-2:2));
        ymax=max(3.5,1.1*max(abs(r))); ylim(ax,[-ymax ymax]);
        % ticks follow the plotted range: unit steps up to 7, steps of 5 above
        step=1+4*(ymax>7); yticks(ax,step*(-floor(ymax/step):floor(ymax/step)));
        xlabel(ax,'f / Hz'); ylabel(ax,'(Z_H - Z_{obs}) / s_H');
        style(ax,14,16);
        save_pdf(fig,fullfile(folder,['bht_residual_' tag '.pdf']),13,8.5);
    end

    fig=new_figure(15.5,8.5); ax=axes(fig,'Position',[.1 .22 .85 .71]);
    r=struct('freq',b.freq,'Z',b.Z,'bht',b);
    drttools_plot(r,ax,'scores');
    style(ax,11,12);
    lg=legend(ax); set(lg,'FontSize',10,'Box','off');
    save_pdf(fig,fullfile(folder,'bht_scores.pdf'),15.5,8.5);
end

function fig=new_figure(w,h)
    fig=figure('Visible','off','Color','w','Units','centimeters', ...
        'Position',[2 2 w h],'PaperUnits','centimeters', ...
        'PaperSize',[w h],'PaperPosition',[0 0 w h]);
end
function style(ax,ticks,labels)
    set(ax,'FontName','Helvetica','FontUnits','points','FontSize',ticks, ...
        'TickDir','in','Box','on','LineWidth',.75,'XMinorTick','on', ...
        'XGrid','on','YGrid','on','GridColor',[.7 .7 .7],'GridAlpha',.28);
    set([ax.XLabel,ax.YLabel],'FontName','Helvetica','FontSize',labels,'Interpreter','tex');
end
function save_pdf(fig,file,w,h)
    set(fig,'PaperUnits','centimeters','PaperSize',[w h],'PaperPosition',[0 0 w h]);
    print(fig,file,'-dpdf','-vector'); close(fig);
end
